#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "taichi/ir/snode.h"
#include "taichi/struct/dense_snode_schema.h"
#include "taichi/common/commit_hash.h"
#include "taichi/common/runtime_contract.h"
#include "taichi/aot/argpack_layout.h"
#include "taichi/rhi/cuda/cuda_capability.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/eigen.h"
#include "pybind11/numpy.h"
#include "fp16.h"

#include "taichi/ir/expression_ops.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/statements.h"
#include "taichi/analysis/offline_cache_util.h"
#include "taichi/program/graph_builder.h"
#include "taichi/program/graph_kernel_composer.h"
#include "taichi/program/graph_value_program.h"
#include "taichi/program/graph_value_fusion.h"
#include "taichi/program/cuda_scan_capture.h"
#include "taichi/program/cuda_cublaslt_capture.h"
#include "taichi/program/cuda_cutensor_capture.h"
#include "taichi/program/cuda_cusparselt_capture.h"
#include "taichi/program/cuda_cudss_capture.h"
#include "taichi/runtime/cuda/cudss_plan.h"
#include "taichi/program/extension.h"
#include "taichi/program/kernel_compile_request.h"
#include "taichi/program/ndarray.h"
#include "taichi/program/prepared_primitive.h"
#include "taichi/runtime/native_operation_registry.h"
#include "taichi/program/matrix.h"
#include "taichi/program/runtime_statistics.h"
#include "taichi/program/storage_view.h"
#include "taichi/python/export_storage_view.h"
#include "taichi/python/export_vulkan_ray_program.h"
#include "taichi/python/export_torch_cuda.h"
#include "taichi/python/export_torch_vulkan.h"
#include "taichi/python/export_external_cuda_call.h"
#include "taichi/program/vulkan_ray_program.h"
#include "taichi/python/export.h"
#include "taichi/math/svd.h"
#include "taichi/system/timeline.h"
#include "taichi/system/profiler_annotation.h"
#include "taichi/util/environ_config.h"
#include "taichi/codegen/spirv/spv_stats.h"
#include "taichi/python/snode_registry.h"
#include "taichi/aot/graph_data.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/runtime/gfx/graph_recording.h"
#include "taichi/ir/mesh.h"

#include "taichi/program/kernel_profiler.h"
#if defined(TI_WITH_CUDA)
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/cuda_artifact_provider.h"
#include "taichi/runtime/cuda/cuda_compileiq_protocol.h"
#include "taichi/runtime/cuda/graph_binding_frame.h"
#include "taichi/runtime/cuda/graph_memory_pool.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#endif
#if defined(TI_WITH_VULKAN)
#include "taichi/codegen/spirv/compiled_kernel_data.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_pipeline_diagnostics.h"
#endif
#include "taichi/python/lang/export_lang_bindings.h"
#include "taichi/python/lang/export_lang_metadata.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

namespace {
py::dict runtime_trace_snapshot_to_dict(
    const lang::RuntimeTraceSnapshot &snapshot) {
  py::dict result;
  result["program_domain"] = snapshot.program_domain;
  result["session"] = snapshot.session;
  result["enabled"] = snapshot.enabled;
  result["max_threads"] = snapshot.max_threads;
  result["events_per_thread"] = snapshot.events_per_thread;
  result["event_capacity"] = snapshot.event_capacity;
  result["allocated_bytes"] = snapshot.allocated_bytes;
  result["recorded_events"] = snapshot.recorded_events;
  result["dropped_events"] = snapshot.dropped_events;
  return result;
}

py::dict primitive_workspace_snapshot_to_dict(
    const lang::PrimitiveWorkspaceSnapshot &snapshot) {
  py::dict result;
  result["budget_bytes"] = snapshot.budget_bytes;
  result["reserved_bytes"] = snapshot.reserved_bytes;
  result["in_use_bytes"] = snapshot.in_use_bytes;
  result["persistent_bytes"] = snapshot.persistent_bytes;
  result["reclaimable_bytes"] = snapshot.reclaimable_bytes;
  result["over_budget_bytes"] = snapshot.over_budget_bytes;
  result["peak_reserved_bytes"] = snapshot.peak_reserved_bytes;
  result["peak_in_use_bytes"] = snapshot.peak_in_use_bytes;
  result["entries"] = snapshot.entries;
  result["active_leases"] = snapshot.active_leases;
  result["acquisitions"] = snapshot.acquisitions;
  result["cache_hits"] = snapshot.cache_hits;
  result["cache_misses"] = snapshot.cache_misses;
  result["growth_events"] = snapshot.growth_events;
  result["clear_calls"] = snapshot.clear_calls;
  result["cleared_entries"] = snapshot.cleared_entries;
  result["trim_calls"] = snapshot.trim_calls;
  result["evictions"] = snapshot.evictions;
  result["lock_samples"] = snapshot.lock_samples;
  result["lock_contentions"] = snapshot.lock_contentions;
  result["lock_wait_ns"] = snapshot.lock_wait_ns;
  return result;
}
}  // namespace

void bind_program_statistics(ProgramBinding &program) {
  program
      .def("set_kernel_profiler_toolkit",
           [](Program *program, const std::string toolkit_name) {
             return program->profiler->set_profiler_toolkit(toolkit_name);
           })
      .def("timeline_clear",
           [](Program *) { Timelines::get_instance().clear(); })
      .def("timeline_save",
           [](Program *, const std::string &fn) {
             Timelines::get_instance().save(fn);
           })
      .def("print_memory_profiler_info", &Program::print_memory_profiler_info)
      .def("finalize", &Program::finalize,
           py::call_guard<py::gil_scoped_release>())
      .def("get_total_compilation_time", &Program::get_total_compilation_time)
      .def("get_snode_num_dynamically_allocated",
           &Program::get_snode_num_dynamically_allocated)
      .def("reset_hash_snode_probe_stats",
           &Program::reset_hash_snode_probe_stats)
      .def("get_hash_snode_probe_stats",
           [](Program *program) {
             auto raw = program->get_hash_snode_probe_stats();
             py::dict ret;
             ret["insert_count"] = raw.size() > 0 ? raw[0] : 0;
             ret["insert_total"] = raw.size() > 1 ? raw[1] : 0;
             ret["insert_max"] = raw.size() > 2 ? raw[2] : 0;
             ret["lookup_count"] = raw.size() > 3 ? raw[3] : 0;
             ret["lookup_total"] = raw.size() > 4 ? raw[4] : 0;
             ret["lookup_max"] = raw.size() > 5 ? raw[5] : 0;
             ret["insert_mean"] =
                 raw.size() > 1 && raw[0] > 0 ? double(raw[1]) / raw[0] : 0.0;
             ret["lookup_mean"] =
                 raw.size() > 4 && raw[3] > 0 ? double(raw[4]) / raw[3] : 0.0;
             return ret;
           })
      .def("synchronize", &Program::synchronize)
      .def("_try_submit_pending", &Program::try_submit_pending,
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_conditional_rendering_available", [](Program &program) {
        Device *device = program.get_graphics_device();
        return device != nullptr && device->supports_conditional_commands();
      })
      .def("_vulkan_max_compute_work_group_count_x", [](Program &program) {
#if defined(TI_WITH_VULKAN)
        auto *device = dynamic_cast<vulkan::VulkanDevice *>(
            program.get_graphics_device());
        TI_ERROR_IF(device == nullptr,
                    "Vulkan compute dispatch limits require an active Vulkan "
                    "device");
        return static_cast<std::uint64_t>(
            device->get_vk_physical_device_props()
                .limits.maxComputeWorkGroupCount[0]);
#else
        TI_ERROR("Vulkan compute dispatch limits are unavailable in this build");
        return std::uint64_t{0};
#endif
      })
      .def("_debug_vulkan_queue_submission_stats", [](Program &program) {
        py::dict result;
#if defined(TI_WITH_VULKAN)
        auto *device = dynamic_cast<vulkan::VulkanDevice *>(
            program.get_graphics_device());
        if (device != nullptr) {
          const auto snapshot = device->queue_submission_snapshot();
          result["supported"] = true;
          result["queue_submit_calls"] = snapshot.queue_submit_calls;
          result["submitted_command_buffers"] =
              snapshot.submitted_command_buffers;
          result["batched_queue_submit_calls"] =
              snapshot.batched_queue_submit_calls;
          result["batched_command_buffers"] =
              snapshot.batched_command_buffers;
          return result;
        }
#endif
        result["supported"] = false;
        result["queue_submit_calls"] = 0;
        result["submitted_command_buffers"] = 0;
        result["batched_queue_submit_calls"] = 0;
        result["batched_command_buffers"] = 0;
        return result;
      })
      .def("_runtime_has_fatal_fault", &Program::runtime_has_fatal_fault)
      .def("_runtime_fault_snapshot", [](const Program &program) {
        return runtime_fault_snapshot_to_dict(program.runtime_fault_snapshot());
      })
      .def("_debug_inject_runtime_fault",
           &Program::debug_inject_runtime_fault)
      .def("_debug_runtime_fault_state", [](const Program &program) {
        const RuntimeFaultSnapshot snapshot = program.runtime_fault_snapshot();
        py::dict result;
        result["state"] = runtime_lifecycle_state_name(snapshot.state);
        result["domain"] = snapshot.program_domain;
        result["rejected_submissions"] = snapshot.rejected_submissions;
        if (snapshot.first_fault) {
          const RuntimeFaultRecord &fault = *snapshot.first_fault;
          result["backend"] = arch_name(fault.backend);
          result["backend_code"] = fault.backend_code;
          result["sequence"] = fault.submission_sequence;
          result["operation"] = fault.operation;
          result["message"] = fault.message;
        } else {
          result["backend"] = py::none();
          result["backend_code"] = py::none();
          result["sequence"] = py::none();
          result["operation"] = py::none();
          result["message"] = py::none();
        }
        return result;
      })
      .def("_debug_reset_ordinary_launch_attribution",
           &Program::debug_reset_ordinary_launch_attribution)
      .def("_debug_ordinary_launch_attribution",
           &Program::debug_ordinary_launch_attribution)
      .def("_runtime_statistics_snapshot", [](Program &program) {
        RuntimeStatisticsSnapshot snapshot;
        {
          // A Graph transaction may retain the submission lock across Python
          // native calls. Do not hold the GIL while waiting for that owner to
          // finish; it must reacquire the GIL before releasing its transaction.
          py::gil_scoped_release release;
          snapshot = program.runtime_statistics_snapshot();
        }
        auto optional_counter =
            [](const RuntimeOptionalCounter &counter) -> py::object {
          if (!counter.available) {
            return py::none();
          }
          return py::int_(counter.value);
        };

        py::dict submission;
        submission["kernel_submissions"] =
            snapshot.submission.kernel_submissions;
        submission["graph_submissions"] =
            snapshot.submission.graph_submissions;
        submission["graph_backend_submissions"] =
            snapshot.submission.graph_backend_submissions;
        submission["backend_graph_launches"] =
            snapshot.submission.backend_graph_launches;
        submission["native_submissions"] =
            snapshot.submission.native_submissions;
        submission["failed_submissions"] =
            snapshot.submission.failed_submissions;

        py::dict synchronization;
        synchronization["program_syncs"] =
            snapshot.synchronization.program_syncs;
        synchronization["program_sync_wait_ns"] =
            snapshot.synchronization.program_sync_wait_ns;
        synchronization["completion_polls"] =
            snapshot.synchronization.completion_polls;
        synchronization["completion_waits"] =
            snapshot.synchronization.completion_waits;
        synchronization["completion_wait_ns"] =
            snapshot.synchronization.completion_wait_ns;
        synchronization["backend_waits"] =
            optional_counter(snapshot.synchronization.backend_waits);
        synchronization["backend_wait_ns"] =
            optional_counter(snapshot.synchronization.backend_wait_ns);
        synchronization["backend_lock_samples"] =
            optional_counter(snapshot.synchronization.backend_lock_samples);
        synchronization["backend_lock_contentions"] = optional_counter(
            snapshot.synchronization.backend_lock_contentions);
        synchronization["backend_lock_sampled_wait_ns"] = optional_counter(
            snapshot.synchronization.backend_lock_sampled_wait_ns);

        py::dict memory;
        memory["live_resources"] = snapshot.memory.live_resources;
        memory["retiring_resources"] = snapshot.memory.retiring_resources;
        memory["inflight_resources"] = snapshot.memory.inflight_resources;
        const auto &host_allocator_snapshot =
            snapshot.memory.host_allocator;
        py::dict host_allocator;
        host_allocator["requested_live_bytes"] = optional_counter(
            host_allocator_snapshot.requested_live_bytes);
        host_allocator["peak_requested_live_bytes"] = optional_counter(
            host_allocator_snapshot.peak_requested_live_bytes);
        host_allocator["reserved_bytes"] = optional_counter(
            host_allocator_snapshot.reserved_bytes);
        host_allocator["committed_bytes"] = optional_counter(
            host_allocator_snapshot.committed_bytes);
        host_allocator["capacity_bytes"] = optional_counter(
            host_allocator_snapshot.capacity_bytes);
        host_allocator["used_bytes"] =
            optional_counter(host_allocator_snapshot.used_bytes);
        host_allocator["available_bytes"] = optional_counter(
            host_allocator_snapshot.available_bytes);
        host_allocator["alignment_waste_bytes"] = optional_counter(
            host_allocator_snapshot.alignment_waste_bytes);
        host_allocator["unreclaimed_released_bytes"] = optional_counter(
            host_allocator_snapshot.unreclaimed_released_bytes);
        host_allocator["wasted_bytes"] =
            optional_counter(host_allocator_snapshot.wasted_bytes);
        host_allocator["chunk_count"] =
            optional_counter(host_allocator_snapshot.chunk_count);
        host_allocator["slab_chunk_count"] = optional_counter(
            host_allocator_snapshot.slab_chunk_count);
        host_allocator["large_chunk_count"] = optional_counter(
            host_allocator_snapshot.large_chunk_count);
        host_allocator["exclusive_chunk_count"] = optional_counter(
            host_allocator_snapshot.exclusive_chunk_count);
        host_allocator["peak_reserved_bytes"] = optional_counter(
            host_allocator_snapshot.peak_reserved_bytes);
        host_allocator["peak_used_bytes"] = optional_counter(
            host_allocator_snapshot.peak_used_bytes);
        host_allocator["peak_wasted_bytes"] = optional_counter(
            host_allocator_snapshot.peak_wasted_bytes);
        host_allocator["peak_chunk_count"] = optional_counter(
            host_allocator_snapshot.peak_chunk_count);
        memory["host_allocator"] = host_allocator;
        memory["host_requested_live_bytes"] =
            optional_counter(snapshot.memory.host_requested_live_bytes);
        memory["host_raw_bytes"] =
            optional_counter(snapshot.memory.host_raw_bytes);
        memory["host_capacity_bytes"] =
            optional_counter(snapshot.memory.host_capacity_bytes);
        memory["device_requested_live_bytes"] =
            optional_counter(snapshot.memory.device_requested_live_bytes);
        memory["device_raw_bytes"] =
            optional_counter(snapshot.memory.device_raw_bytes);
        memory["device_cached_bytes"] =
            optional_counter(snapshot.memory.device_cached_bytes);
        memory["cuda_mempool_reserved_bytes"] =
            optional_counter(snapshot.memory.cuda_mempool_reserved_bytes);
        memory["cuda_mempool_used_bytes"] =
            optional_counter(snapshot.memory.cuda_mempool_used_bytes);

        py::dict transfer;
        transfer["host_to_device_bytes"] =
            snapshot.transfer.host_to_device_bytes;
        transfer["device_to_host_bytes"] =
            snapshot.transfer.device_to_host_bytes;
        transfer["device_to_device_bytes"] =
            snapshot.transfer.device_to_device_bytes;
        transfer["cuda_vulkan_direct_bytes"] =
            snapshot.transfer.cuda_vulkan_direct_bytes;
        transfer["cuda_vulkan_fallback_bytes"] =
            snapshot.transfer.cuda_vulkan_fallback_bytes;

        py::dict graph;
        graph["captures"] = snapshot.graph.captures;
        graph["recaptures"] = snapshot.graph.recaptures;
        graph["replays"] = snapshot.graph.replays;
        graph["ordinary_fallbacks"] =
            snapshot.graph.ordinary_fallbacks;
        graph["replay_slot_saturation_fallbacks"] =
            snapshot.graph.replay_slot_saturation_fallbacks;

        py::dict display;
        display["accepted_frames"] = snapshot.display.accepted_frames;
        display["submitted_frames"] = snapshot.display.submitted_frames;
        display["dropped_frames"] = snapshot.display.dropped_frames;
        display["accepted_frame_bytes"] =
            snapshot.display.accepted_frame_bytes;

        const RuntimeFaultSnapshot fault_snapshot =
            program.runtime_fault_snapshot();
        py::dict fault;
        fault["state"] = runtime_lifecycle_state_name(fault_snapshot.state);
        fault["first_fatal_faults"] =
            snapshot.fault.first_fatal_faults;
        fault["rejected_submissions"] =
            snapshot.fault.rejected_submissions;
        if (fault_snapshot.first_fault) {
          const RuntimeFaultRecord &first = *fault_snapshot.first_fault;
          py::dict first_fault;
          first_fault["backend"] = arch_name(first.backend);
          first_fault["backend_code"] = first.backend_code;
          first_fault["sequence"] = first.submission_sequence;
          first_fault["operation"] = first.operation;
          first_fault["message"] = first.message;
          fault["first_fault"] = std::move(first_fault);
        } else {
          fault["first_fault"] = py::none();
        }

        py::dict trace;
        trace["recorded_events"] = snapshot.trace.recorded_events;
        trace["dropped_events"] = snapshot.trace.dropped_events;

        py::dict result;
        result["schema_version"] = snapshot.schema_version;
        result["backend"] = arch_name(snapshot.backend);
        result["program_domain"] = snapshot.program_domain;
        result["submission"] = std::move(submission);
        result["synchronization"] = std::move(synchronization);
        result["memory"] = std::move(memory);
        result["transfer"] = std::move(transfer);
        result["graph"] = std::move(graph);
        result["display"] = std::move(display);
        result["fault"] = std::move(fault);
        result["trace"] = std::move(trace);
        return result;
      })
      .def("_primitive_workspace_stats", [](const Program &program) {
        return primitive_workspace_snapshot_to_dict(
            program.primitive_workspace_snapshot());
      })
      .def("_primitive_workspace_set_budget_bytes",
           &Program::set_primitive_workspace_budget)
      .def("_primitive_workspace_clear", &Program::clear_primitive_workspaces,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "_runtime_trace_start",
          [](Program &program, std::size_t max_threads,
             std::size_t events_per_thread) {
            RuntimeTraceSnapshot snapshot;
            {
              py::gil_scoped_release release;
              snapshot =
                  program.runtime_trace().start(max_threads, events_per_thread);
            }
            return runtime_trace_snapshot_to_dict(snapshot);
          },
          py::arg("max_threads") = RuntimeTraceRecorder::kDefaultMaxThreads,
          py::arg("events_per_thread") =
              RuntimeTraceRecorder::kDefaultEventsPerThread)
      .def("_runtime_trace_stop", [](Program &program) {
        RuntimeTraceSnapshot snapshot;
        {
          py::gil_scoped_release release;
          snapshot = program.runtime_trace().stop();
        }
        return runtime_trace_snapshot_to_dict(snapshot);
      })
      .def("_runtime_trace_snapshot", [](const Program &program) {
        return runtime_trace_snapshot_to_dict(program.runtime_trace().snapshot());
      })
      .def("_runtime_trace_export", [](const Program &program,
                                        const std::string &path) {
        py::gil_scoped_release release;
        return program.runtime_trace().export_chrome_trace(path);
      });
}

}  // namespace taichi::lang_bindings
