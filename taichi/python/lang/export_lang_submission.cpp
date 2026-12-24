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
#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

namespace {
class PythonScalarArgumentPatchPlan {
 public:
  PythonScalarArgumentPatchPlan(std::vector<int> indices, std::string kinds) {
    TI_ERROR_IF(indices.size() != kinds.size(),
                "Scalar argument patch indices and kinds must have equal size");
    py::module_ numpy = py::module_::import("numpy");
    numpy_floating_ = numpy.attr("floating");
    numpy_integer_ = numpy.attr("integer");
    entries_.reserve(indices.size());
    for (std::size_t position = 0; position < indices.size(); ++position) {
      TI_ERROR_IF(indices[position] < 0,
                  "Scalar argument patch indices must be non-negative");
      const char kind = kinds[position];
      TI_ERROR_IF(kind != 'f' && kind != 'i' && kind != 'u',
                  "Scalar argument patch kind must be f, i, or u");
      entries_.push_back({indices[position], kind, {indices[position]}});
    }
  }

  int apply(lang::LaunchContextBuilder &context,
            const py::sequence &args) const {
    for (const Entry &entry : entries_) {
      TI_ERROR_IF(static_cast<std::size_t>(entry.index) >= args.size(),
                  "Scalar argument patch index is outside the argument tuple");
      const py::handle value = args[entry.index];
      const bool integer =
          PyLong_Check(value.ptr()) || is_instance(value, numpy_integer_);
      if (entry.kind == 'f') {
        const bool real =
            integer || PyFloat_Check(value.ptr()) ||
            is_instance(value, numpy_floating_);
        if (!real) {
          return entry.index;
        }
        context.set_arg_float(entry.arg_id, py::cast<double>(value));
      } else {
        if (!integer) {
          return entry.index;
        }
        if (entry.kind == 'i') {
          context.set_arg_int(entry.arg_id, py::cast<std::int64_t>(value));
        } else {
          context.set_arg_uint(entry.arg_id, py::cast<std::uint64_t>(value));
        }
      }
    }
    return -1;
  }

 private:
  struct Entry {
    int index;
    char kind;
    std::vector<int> arg_id;
  };

  static bool is_instance(const py::handle &value,
                          const py::object &type) {
    const int result = PyObject_IsInstance(value.ptr(), type.ptr());
    if (result < 0) {
      throw py::error_already_set();
    }
    return result != 0;
  }

  std::vector<Entry> entries_;
  py::object numpy_floating_;
  py::object numpy_integer_;
};
}  // namespace

void bind_submission_types(py::module &m) {
  // Internal F2 validation surface. The public API remains Graph.run() -> None
  // until CPU/CUDA/Vulkan Ticket semantics and reset/fault lifetime complete
  // the F2.3 acceptance gate.
  py::class_<RuntimeCompletion>(m, "_RuntimeCompletion")
      .def("done", &RuntimeCompletion::done,
           py::call_guard<py::gil_scoped_release>())
      .def("wait", &RuntimeCompletion::wait,
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("backend", [](const RuntimeCompletion &value) {
        return arch_name(value.backend());
      })
      .def_property_readonly("program_domain",
                             &RuntimeCompletion::program_domain)
      .def_property_readonly("sequence", &RuntimeCompletion::sequence)
      .def_property_readonly("has_backend_work",
                             &RuntimeCompletion::has_backend_work)
      .def_property_readonly("first_error",
                             &RuntimeCompletion::first_error_message)
      .def("_gpu_timing", [](const RuntimeCompletion &value) {
        const auto snapshot = value.gpu_timing_snapshot();
        py::dict result;
        result["available"] = snapshot.available;
        result["duration_ns"] = snapshot.duration_ns;
        result["exact"] = snapshot.exact;
        result["measurement_path_changed"] =
            snapshot.measurement_path_changed;
        result["stream_id"] = snapshot.stream_id;
        result["driver_owned_bytes"] = snapshot.driver_owned_bytes;
        result["driver_owned_bytes_known"] =
            snapshot.driver_owned_bytes_known;
        result["status"] = snapshot.status;
        return result;
      })
      .def("_gpu_region_timings", [](const RuntimeCompletion &value) {
        py::list results;
        for (const auto &region : value.gpu_region_timing_snapshots()) {
          py::dict result;
          result["path_id"] = region.path_id;
          result["available"] = region.timing.available;
          result["duration_ns"] = region.timing.duration_ns;
          result["exact"] = region.timing.exact;
          result["measurement_path_changed"] =
              region.timing.measurement_path_changed;
          result["stream_id"] = region.timing.stream_id;
          result["driver_owned_bytes"] = region.timing.driver_owned_bytes;
          result["driver_owned_bytes_known"] =
              region.timing.driver_owned_bytes_known;
          result["status"] = region.timing.status;
          results.append(std::move(result));
        }
        return results;
      });

  py::class_<Program::RuntimeSubmissionTransaction>(
      m, "_RuntimeSubmissionTransaction")
      .def("_abort", &Program::RuntimeSubmissionTransaction::abort,
           py::call_guard<py::gil_scoped_release>())
      .def("_mark_submission",
           &Program::RuntimeSubmissionTransaction::mark_submission)
      .def("_begin_gpu_region_timing",
           &Program::RuntimeSubmissionTransaction::begin_gpu_region_timing)
      .def("_end_gpu_region_timing",
           &Program::RuntimeSubmissionTransaction::end_gpu_region_timing)
      .def("_submission_statistics",
           [](const Program::RuntimeSubmissionTransaction &transaction) {
        const RuntimeSubmissionStatistics snapshot =
            transaction.submission_statistics();
        py::dict result;
        result["kernel_submissions"] = snapshot.kernel_submissions;
        result["graph_submissions"] = snapshot.graph_submissions;
        result["graph_backend_submissions"] =
            snapshot.graph_backend_submissions;
        result["backend_graph_launches"] =
            snapshot.backend_graph_launches;
        result["native_submissions"] = snapshot.native_submissions;
        return result;
      })
      .def(
          "_finish_blocking",
          [](Program::RuntimeSubmissionTransaction &value) {
            return value.finish_with_wait_mode(true);
          },
          py::call_guard<py::gil_scoped_release>())
      .def("_finish", &Program::RuntimeSubmissionTransaction::finish,
           py::call_guard<py::gil_scoped_release>());

  py::class_<Program::ExternalCudaSubmissionScope>(
      m, "_ExternalCudaSubmissionScope")
      .def("_commit",
           [](Program::ExternalCudaSubmissionScope &scope,
              const std::vector<Ndarray *> &ndarrays, bool failed) {
             std::vector<const Ndarray *> views(ndarrays.begin(),
                                                ndarrays.end());
             scope.commit(views, failed);
           },
           py::arg("ndarrays"), py::arg("failed") = false);

  py::class_<PythonScalarArgumentPatchPlan>(m, "_ScalarArgumentPatchPlan")
      .def(py::init<std::vector<int>, std::string>(), py::arg("indices"),
           py::arg("kinds"))
      .def("apply", &PythonScalarArgumentPatchPlan::apply, py::arg("context"),
           py::arg("args"));

  py::class_<Program::RegisteredKernelExecutionPlanLaunchScope>(
      m, "_RegisteredKernelExecutionPlanLaunchScope")
      .def("launch",
           &Program::RegisteredKernelExecutionPlanLaunchScope::launch,
           py::arg("context"), py::call_guard<py::gil_scoped_release>());

  py::class_<Program::RegisteredKernelExecutionPlan>(
      m, "_RegisteredKernelExecutionPlan")
      .def(
          "launch", &Program::RegisteredKernelExecutionPlan::launch,
          py::arg("program"), py::arg("context"),
          py::call_guard<py::gil_scoped_release>())
      .def("_begin_launch",
           &Program::RegisteredKernelExecutionPlan::begin_launch,
           py::arg("program"), py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "has_snode_tree_dependencies",
          &Program::RegisteredKernelExecutionPlan::
              has_snode_tree_dependencies);
}

void bind_program_completion(ProgramBinding &program) {
  program
      .def("_record_runtime_completion",
           [](Program &program) { return program.record_runtime_completion(); },
           py::call_guard<py::gil_scoped_release>())
      .def("_inside_runtime_submission", [](Program &program) {
        return runtime_completion_detail::active_runtime_submission_program() ==
               &program;
      })
      .def("_record_ndarray_retirement_completion", [](Program &program) {
        // Nested allocations can retire arrays while a submission holds the
        // reader gate. Its closing completion covers those leases.
        if (runtime_completion_detail::active_runtime_submission_program() !=
            &program) {
          program.record_runtime_completion();
        }
      }, py::call_guard<py::gil_scoped_release>())
      .def("_record_runtime_graph_submission", [](Program &program) {
        program.record_runtime_submission_stat(RuntimeSubmissionKind::kGraph);
      })
      .def("_begin_runtime_submission_transaction",
           &Program::begin_runtime_submission_transaction,
           py::call_guard<py::gil_scoped_release>(),
           py::arg("gpu_timing") = false,
           py::arg("cuda_concurrent_batch") = false)
      .def("_begin_external_cuda_submission",
           &Program::begin_external_cuda_submission,
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_external_cuda_storage",
           &Program::prepare_external_cuda_storage,
           // An active Python submission owner must be able to regain the
           // GIL and retire its transaction while these native guards wait.
           py::call_guard<py::gil_scoped_release>(),
           py::arg("descriptors"), py::arg("writable"),
           py::arg("textures") = std::vector<const Texture *>{})
      .def("_invoke_external_cuda_prepared",
           &Program::invoke_external_cuda_prepared)
      .def("_debug_runtime_completion_stats",
           &Program::debug_runtime_completion_stats)
      .def("_set_cpu_scheduler_telemetry_enabled",
           &Program::set_cpu_scheduler_telemetry_enabled,
           py::arg("enabled"))
      .def("_debug_cpu_scheduler_telemetry",
           &Program::debug_cpu_scheduler_telemetry,
           py::arg("reset") = false)
      .def("_debug_kernel_definition_count", [](const Program &program) {
        auto lock = program.acquire_kernel_definition_lock();
        return program.kernels.size();
      });
}

}  // namespace taichi::lang_bindings
