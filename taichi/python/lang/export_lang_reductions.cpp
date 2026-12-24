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

void bind_cuda_reductions(ProgramBinding &program) {
  program
      .def("cuda_device_reduce_available",
           &Program::cuda_device_reduce_available)
      .def("cuda_device_reduce_clear_workspace",
           &Program::cuda_device_reduce_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_reduce_workspace_bytes",
           &Program::cuda_device_reduce_workspace_bytes)
      .def("cuda_device_reduce_ndarray",
           tracked_native_program_method(&Program::cuda_device_reduce_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_reduce_member_ndarray",
           tracked_native_program_method(&Program::cuda_device_reduce_member_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("offset"), py::arg("stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_reduce_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_reduce_strided_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("output_offset"), py::arg("output_stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_reduce_dense_field",
           tracked_native_program_method(&Program::cuda_device_reduce_dense_field),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_reduce_dense_field_packed",
           tracked_native_program_method(&Program::cuda_device_reduce_dense_field_packed),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("lane_count"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_available", &Program::cuda_cub_reduce_available)
      .def("cuda_cub_reduce_clear_workspace",
           &Program::cuda_cub_reduce_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_workspace_bytes",
           &Program::cuda_cub_reduce_workspace_bytes)
      .def("cuda_device_check_count_available",
           &Program::cuda_device_check_count_available)
      .def("cuda_device_check_count_clear_workspace",
           &Program::cuda_device_check_count_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_check_count_workspace_bytes",
           &Program::cuda_device_check_count_workspace_bytes)
      .def("cuda_device_check_count_ndarray",
           tracked_native_program_method(&Program::cuda_device_check_count_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("check_op"),
           py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_check_count_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_check_count_strided_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("check_op"), py::arg("lower"),
           py::arg("upper"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_check_count_dense_field",
           tracked_native_program_method(&Program::cuda_device_check_count_dense_field), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("n"),
           py::arg("check_op"), py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_metric_reduce_available",
           &Program::cuda_device_metric_reduce_available)
      .def("cuda_device_metric_reduce_value_type_available",
           &Program::cuda_device_metric_reduce_value_type_available,
           py::arg("value_type"))
      .def("cuda_device_metric_reduce_clear_workspace",
           &Program::cuda_device_metric_reduce_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_metric_reduce_workspace_bytes",
           &Program::cuda_device_metric_reduce_workspace_bytes)
      .def("cuda_device_metric_reduce_ndarray",
           tracked_native_program_method(&Program::cuda_device_metric_reduce_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_metric_reduce_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_metric_reduce_strided_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("other_offset"), py::arg("other_stride"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_metric_reduce_dense_field",
           tracked_native_program_method(&Program::cuda_device_metric_reduce_dense_field), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("metric_op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_metric_reduce_dense_field_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_metric_reduce_dense_field_strided_ndarray),
           py::arg("field"), py::arg("array"), py::arg("output"),
           py::arg("value_type"), py::arg("n"), py::arg("array_offset"),
           py::arg("array_stride"), py::arg("field_is_values"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_check_count_available",
           &Program::cuda_cub_check_count_available)
      .def("cuda_cub_check_count_clear_workspace",
           &Program::cuda_cub_check_count_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_check_count_workspace_bytes",
           &Program::cuda_cub_check_count_workspace_bytes)
      .def("cuda_cub_check_count_ndarray",
           tracked_native_program_method(&Program::cuda_cub_check_count_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("check_op"),
           py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_check_count_strided_ndarray",
           tracked_native_program_method(&Program::cuda_cub_check_count_strided_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("check_op"), py::arg("lower"),
           py::arg("upper"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_check_count_dense_field",
           tracked_native_program_method(&Program::cuda_cub_check_count_dense_field), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("n"),
           py::arg("check_op"), py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_metric_reduce_available",
           &Program::cuda_cub_metric_reduce_available)
      .def("cuda_cub_metric_reduce_value_type_available",
           &Program::cuda_cub_metric_reduce_value_type_available,
           py::arg("value_type"))
      .def("cuda_cub_metric_reduce_clear_workspace",
           &Program::cuda_cub_metric_reduce_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_metric_reduce_workspace_bytes",
           &Program::cuda_cub_metric_reduce_workspace_bytes)
      .def("cuda_cub_metric_reduce_ndarray",
           tracked_native_program_method(&Program::cuda_cub_metric_reduce_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_metric_reduce_strided_ndarray",
           tracked_native_program_method(&Program::cuda_cub_metric_reduce_strided_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("other_offset"), py::arg("other_stride"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_metric_reduce_dense_field",
           tracked_native_program_method(&Program::cuda_cub_metric_reduce_dense_field), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("metric_op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_metric_reduce_dense_field_strided_ndarray",
           tracked_native_program_method(&Program::cuda_cub_metric_reduce_dense_field_strided_ndarray),
           py::arg("field"), py::arg("array"), py::arg("output"),
           py::arg("value_type"), py::arg("n"), py::arg("array_offset"),
           py::arg("array_stride"), py::arg("field_is_values"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_ndarray", tracked_native_program_method(&Program::cuda_cub_reduce_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("op"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_member_ndarray",
           tracked_native_program_method(&Program::cuda_cub_reduce_member_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_strided_ndarray",
           tracked_native_program_method(&Program::cuda_cub_reduce_strided_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("output_offset"), py::arg("output_stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_dense_field", tracked_native_program_method(&Program::cuda_cub_reduce_dense_field),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_reduce_dense_field_packed",
           tracked_native_program_method(&Program::cuda_cub_reduce_dense_field_packed), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_cpu_reductions(ProgramBinding &program) {
  program
      .def("cpu_reduce_available", &Program::cpu_reduce_available)
      .def("cpu_reduce_workspace_bytes", &Program::cpu_reduce_workspace_bytes)
      .def("cpu_check_count_available", &Program::cpu_check_count_available)
      .def("cpu_check_count_workspace_bytes",
           &Program::cpu_check_count_workspace_bytes)
      .def("cpu_check_count_ndarray", tracked_native_program_method(&Program::cpu_check_count_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("check_op"), py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_check_count_strided_ndarray",
           tracked_native_program_method(&Program::cpu_check_count_strided_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("check_op"), py::arg("lower"),
           py::arg("upper"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_check_count_dense_field", tracked_native_program_method(&Program::cpu_check_count_dense_field),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("check_op"), py::arg("lower"),
           py::arg("upper"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_metric_reduce_available", &Program::cpu_metric_reduce_available)
      .def("cpu_metric_reduce_value_type_available",
           &Program::cpu_metric_reduce_value_type_available,
           py::arg("value_type"))
      .def("cpu_metric_reduce_workspace_bytes",
           &Program::cpu_metric_reduce_workspace_bytes)
      .def("cpu_metric_reduce_ndarray", tracked_native_program_method(&Program::cpu_metric_reduce_ndarray),
           py::arg("values"), py::arg("other"), py::arg("output"),
           py::arg("value_type"), py::arg("metric_op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_metric_reduce_strided_ndarray",
           tracked_native_program_method(&Program::cpu_metric_reduce_strided_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("other_offset"), py::arg("other_stride"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_metric_reduce_dense_field",
           tracked_native_program_method(&Program::cpu_metric_reduce_dense_field), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("metric_op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_metric_reduce_dense_field_strided_ndarray",
           tracked_native_program_method(&Program::cpu_metric_reduce_dense_field_strided_ndarray),
           py::arg("field"), py::arg("array"), py::arg("output"),
           py::arg("value_type"), py::arg("n"), py::arg("array_offset"),
           py::arg("array_stride"), py::arg("field_is_values"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_reduce_ndarray", tracked_native_program_method(&Program::cpu_reduce_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("op"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_reduce_member_ndarray",
           tracked_native_program_method(&Program::cpu_reduce_member_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_reduce_strided_ndarray", tracked_native_program_method(&Program::cpu_reduce_strided_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("output_offset"), py::arg("output_stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_reduce_dense_field", tracked_native_program_method(&Program::cpu_reduce_dense_field),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_reduce_dense_field_packed",
           tracked_native_program_method(&Program::cpu_reduce_dense_field_packed), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_vulkan_reductions(ProgramBinding &program) {
  program
      .def("vulkan_reduce_available", &Program::vulkan_reduce_available)
      .def("vulkan_reduce_clear_workspace",
           &Program::vulkan_reduce_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_workspace_bytes",
           &Program::vulkan_reduce_workspace_bytes)
      .def("vulkan_check_count_available",
           &Program::vulkan_check_count_available)
      .def("vulkan_check_count_clear_workspace",
           &Program::vulkan_check_count_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_check_count_workspace_bytes",
           &Program::vulkan_check_count_workspace_bytes)
      .def("vulkan_check_count_value_type_available",
           &Program::vulkan_check_count_value_type_available,
           py::arg("value_type"))
      .def("vulkan_check_count_ndarray", tracked_native_program_method(&Program::vulkan_check_count_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("check_op"), py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_check_count_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_check_count_strided_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("check_op"), py::arg("lower"),
           py::arg("upper"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_check_count_dense_field",
           tracked_native_program_method(&Program::vulkan_check_count_dense_field), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("n"),
           py::arg("check_op"), py::arg("lower"), py::arg("upper"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_metric_reduce_available",
           &Program::vulkan_metric_reduce_available)
      .def("vulkan_metric_reduce_clear_workspace",
           &Program::vulkan_metric_reduce_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_metric_reduce_workspace_bytes",
           &Program::vulkan_metric_reduce_workspace_bytes)
      .def("vulkan_metric_reduce_value_type_available",
           &Program::vulkan_metric_reduce_value_type_available,
           py::arg("value_type"))
      .def("vulkan_metric_reduce_ndarray",
           tracked_native_program_method(&Program::vulkan_metric_reduce_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_metric_reduce_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_metric_reduce_strided_ndarray), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("other_offset"), py::arg("other_stride"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_metric_reduce_dense_field",
           tracked_native_program_method(&Program::vulkan_metric_reduce_dense_field), py::arg("values"),
           py::arg("other"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("metric_op"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_metric_reduce_dense_field_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_metric_reduce_dense_field_strided_ndarray),
           py::arg("field"), py::arg("array"), py::arg("output"),
           py::arg("value_type"), py::arg("n"), py::arg("array_offset"),
           py::arg("array_stride"), py::arg("field_is_values"),
           py::arg("metric_op"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_value_type_available",
           &Program::vulkan_reduce_value_type_available,
           py::arg("value_type"))
      .def("vulkan_reduce_ndarray", tracked_native_program_method(&Program::vulkan_reduce_ndarray),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("op"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_member_ndarray",
           tracked_native_program_method(&Program::vulkan_reduce_member_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_reduce_strided_ndarray), py::arg("values"),
           py::arg("output"), py::arg("value_type"),
           py::arg("values_offset"), py::arg("values_stride"),
           py::arg("output_offset"), py::arg("output_stride"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_dense_field", tracked_native_program_method(&Program::vulkan_reduce_dense_field),
           py::arg("values"), py::arg("output"), py::arg("value_type"),
           py::arg("n"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_dense_field_packed",
           tracked_native_program_method(&Program::vulkan_reduce_dense_field_packed), py::arg("values"),
           py::arg("output"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_reduce_i32_ndarray",
           tracked_native_program_method(&Program::vulkan_reduce_i32_ndarray), py::arg("values"),
           py::arg("output"), py::arg("op"),
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
