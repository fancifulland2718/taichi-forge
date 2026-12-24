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
#include "taichi/python/lang/export_lang_tracking.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_cuda_histogram(ProgramBinding &program) {
  program
      .def("cuda_device_histogram_available",
           &Program::cuda_device_histogram_available)
      .def("cuda_device_histogram_ndarray",
           tracked_native_program_method(&Program::cuda_device_histogram_ndarray),
           py::arg("values"), py::arg("bins"), py::arg("value_type"),
           py::arg("bin_type") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_histogram_dense_field",
           tracked_native_program_method(&Program::cuda_device_histogram_dense_field),
           py::arg("values"), py::arg("bins"), py::arg("value_type"),
           py::arg("bin_type"), py::arg("n"), py::arg("num_bins"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_histogram_clear_workspace",
           &Program::cuda_device_histogram_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_histogram_workspace_bytes",
           &Program::cuda_device_histogram_workspace_bytes)
      .def("cuda_cub_histogram_available",
           &Program::cuda_cub_histogram_available)
      .def("cuda_cub_histogram_clear_workspace",
           &Program::cuda_cub_histogram_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_histogram_workspace_bytes",
           &Program::cuda_cub_histogram_workspace_bytes)
      .def("cuda_cub_histogram_ndarray",
           tracked_native_program_method(&Program::cuda_cub_histogram_ndarray), py::arg("values"),
           py::arg("bins"), py::arg("value_type"), py::arg("bin_type") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_histogram_i32_ndarray",
           tracked_native_program_method(&Program::cuda_cub_histogram_i32_ndarray), py::arg("values"),
           py::arg("bins"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_histogram_dense_field",
           tracked_native_program_method(&Program::cuda_cub_histogram_dense_field), py::arg("values"),
           py::arg("bins"), py::arg("value_type"), py::arg("bin_type"),
           py::arg("n"), py::arg("num_bins"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_cpu_histogram(ProgramBinding &program) {
  program
      .def("cpu_histogram_available", &Program::cpu_histogram_available)
      .def("cpu_histogram_workspace_bytes",
           &Program::cpu_histogram_workspace_bytes)
      .def("cpu_histogram_ndarray", tracked_native_program_method(&Program::cpu_histogram_ndarray),
           py::arg("values"), py::arg("bins"), py::arg("value_type"),
           py::arg("bin_type") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_histogram_i32_ndarray",
           tracked_native_program_method(&Program::cpu_histogram_i32_ndarray), py::arg("values"),
           py::arg("bins"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_histogram_dense_field", tracked_native_program_method(&Program::cpu_histogram_dense_field),
           py::arg("values"), py::arg("bins"), py::arg("value_type"),
           py::arg("bin_type"), py::arg("n"), py::arg("num_bins"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_vulkan_histogram(ProgramBinding &program) {
  program
      .def("vulkan_histogram_available",
           &Program::vulkan_histogram_available)
      .def("vulkan_histogram_clear_workspace",
           &Program::vulkan_histogram_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_histogram_workspace_bytes",
           &Program::vulkan_histogram_workspace_bytes)
      .def("vulkan_histogram_value_type_available",
           &Program::vulkan_histogram_value_type_available,
           py::arg("value_type"), py::arg("bin_type") = 0)
      .def("vulkan_histogram_ndarray", tracked_native_program_method(&Program::vulkan_histogram_ndarray),
           py::arg("values"), py::arg("bins"), py::arg("value_type"),
           py::arg("bin_type") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_histogram_i32_ndarray",
           tracked_native_program_method(&Program::vulkan_histogram_i32_ndarray), py::arg("values"),
           py::arg("bins"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_histogram_dense_field",
           tracked_native_program_method(&Program::vulkan_histogram_dense_field), py::arg("values"),
           py::arg("bins"), py::arg("value_type"), py::arg("bin_type"),
           py::arg("n"), py::arg("num_bins"),
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
