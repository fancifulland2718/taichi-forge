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

void bind_cuda_data_movement(ProgramBinding &program) {
  program
      .def("cuda_device_transform_available",
           &Program::cuda_device_transform_available)
      .def("cuda_toolkit_transform_available",
           &Program::cuda_toolkit_transform_available)
      .def("cuda_device_transform_affine_ndarray",
           tracked_native_program_method(&Program::cuda_device_transform_affine_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_transform_affine_member_ndarray",
           tracked_native_program_method(&Program::cuda_device_transform_affine_member_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("offset"), py::arg("stride"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_transform_affine_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_transform_affine_strided_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_offset"), py::arg("src_stride"),
           py::arg("dst_offset"), py::arg("dst_stride"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_transform_affine_packed_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_transform_affine_packed_strided_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("lane_count"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_transform_affine_dense_field",
           tracked_native_program_method(&Program::cuda_device_transform_affine_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_zero_dense_field",
           tracked_native_program_method(&Program::cuda_device_zero_dense_field), py::arg("dst"),
           py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_merge_available",
           &Program::cuda_device_add_merge_available)
      .def("cuda_device_add_merge_ndarray",
           tracked_native_program_method(&Program::cuda_device_add_merge_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_scaled_ndarray",
           tracked_native_program_method(&Program::cuda_device_add_scaled_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("scale"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_scalar_ndarray_to_ndarray",
           tracked_native_program_method(&Program::cuda_device_add_scalar_ndarray_to_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("scale"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_merge_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_add_merge_strided_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_merge_dense_field",
           tracked_native_program_method(&Program::cuda_device_add_merge_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_scaled_dense_field",
           tracked_native_program_method(&Program::cuda_device_add_scaled_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("scale"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_add_scalar_field_to_dense_field",
           tracked_native_program_method(&Program::cuda_device_add_scalar_field_to_dense_field),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("n"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_indexed_copy_available",
           &Program::cuda_device_indexed_copy_available)
      .def("cuda_device_indexed_copy_payload_available",
           &Program::cuda_device_indexed_copy_payload_available,
           py::arg("item_bytes"))
      .def("cuda_device_gather_ndarray", tracked_native_program_method(&Program::cuda_device_gather_ndarray),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_strided_ndarray",
           tracked_native_program_method(&Program::cuda_device_gather_strided_ndarray), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("item_bytes"),
           py::arg("src_offset"), py::arg("src_stride"),
           py::arg("dst_offset"), py::arg("dst_stride"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_dense_field",
           tracked_native_program_method(&Program::cuda_device_gather_dense_field), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_dense_field_packed",
           tracked_native_program_method(&Program::cuda_device_gather_dense_field_packed), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_dense_field_packed_indices_field",
           tracked_native_program_method(&Program::cuda_device_gather_dense_field_packed_indices_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_dense_field_indices_field",
           tracked_native_program_method(&Program::cuda_device_gather_dense_field_indices_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_add_ndarray",
           tracked_native_program_method(&Program::cuda_device_gather_add_ndarray), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_add_dense_field",
           tracked_native_program_method(&Program::cuda_device_gather_add_dense_field), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_gather_add_dense_field_indices_field",
           tracked_native_program_method(&Program::cuda_device_gather_add_dense_field_indices_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_ndarray",
            tracked_native_program_method(&Program::cuda_device_scatter_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_strided_ndarray",
            tracked_native_program_method(&Program::cuda_device_scatter_strided_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("item_bytes"),
            py::arg("src_offset"), py::arg("src_stride"),
            py::arg("dst_offset"), py::arg("dst_stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_dense_field",
            tracked_native_program_method(&Program::cuda_device_scatter_dense_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_dense_field_packed",
            tracked_native_program_method(&Program::cuda_device_scatter_dense_field_packed), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_dense_field_packed_indices_field",
            tracked_native_program_method(&Program::cuda_device_scatter_dense_field_packed_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::arg("lane_count"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_dense_field_indices_field",
            tracked_native_program_method(&Program::cuda_device_scatter_dense_field_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_add_available",
            &Program::cuda_device_scatter_add_available)
       .def("cuda_device_scatter_add_ndarray",
            tracked_native_program_method(&Program::cuda_device_scatter_add_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_add_member_ndarray",
            tracked_native_program_method(&Program::cuda_device_scatter_add_member_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("offset"), py::arg("stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_add_strided_ndarray",
            tracked_native_program_method(&Program::cuda_device_scatter_add_strided_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_offset"), py::arg("src_stride"),
            py::arg("dst_offset"), py::arg("dst_stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_add_dense_field",
            tracked_native_program_method(&Program::cuda_device_scatter_add_dense_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_scatter_add_dense_field_indices_field",
            tracked_native_program_method(&Program::cuda_device_scatter_add_dense_field_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_bucket_builder_available",
            &Program::cuda_device_bucket_builder_available)
       .def("cuda_device_bucket_builder_i32_ndarray",
            tracked_native_program_method(&Program::cuda_device_bucket_builder_i32_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("cursor"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_bucket_builder_ndarray",
            tracked_native_program_method(&Program::cuda_device_bucket_builder_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("cursor"), py::arg("value_type"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_bucket_builder_dense_field",
            tracked_native_program_method(&Program::cuda_device_bucket_builder_dense_field), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("cursor"), py::arg("value_type"), py::arg("n"),
            py::arg("num_bins"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_available",
            &Program::cuda_device_grouped_reduce_available)
       .def("cuda_device_grouped_reduce_atomic_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_atomic_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_atomic_dense_field",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_atomic_dense_field),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("n"), py::arg("num_groups"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_atomic_member_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_atomic_member_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("offset"), py::arg("stride"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_atomic_strided_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_atomic_strided_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("values_offset"),
            py::arg("values_stride"), py::arg("output_offset"),
            py::arg("output_stride"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_atomic_strided_keys_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_atomic_strided_keys_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("keys_offset"),
            py::arg("keys_stride"), py::arg("values_offset"),
            py::arg("values_stride"), py::arg("output_offset"),
            py::arg("output_stride"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_i32_atomic_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_i32_atomic_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_i32_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_i32_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("offsets"),
            py::arg("scratch"), py::arg("cursor"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("offsets"),
            py::arg("scratch"), py::arg("cursor"), py::arg("value_type"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("cuda_device_grouped_reduce_segmented_strided_keys_ndarray",
            tracked_native_program_method(&Program::cuda_device_grouped_reduce_segmented_strided_keys_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("offsets"), py::arg("scratch"), py::arg("cursor"),
            py::arg("value_type"), py::arg("keys_offset"),
            py::arg("keys_stride"), py::arg("values_offset"),
            py::arg("values_stride"), py::arg("output_offset"),
            py::arg("output_stride"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>());
}

void bind_cpu_data_movement(ProgramBinding &program) {
  program
      .def("cpu_transform_available", &Program::cpu_transform_available)
      .def("cpu_transform_workspace_bytes",
           &Program::cpu_transform_workspace_bytes)
      .def("cpu_transform_affine_ndarray",
           tracked_native_program_method(&Program::cpu_transform_affine_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_transform_affine_member_ndarray",
           tracked_native_program_method(&Program::cpu_transform_affine_member_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_transform_affine_strided_ndarray",
           tracked_native_program_method(&Program::cpu_transform_affine_strided_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_transform_affine_packed_strided_ndarray",
           tracked_native_program_method(&Program::cpu_transform_affine_packed_strided_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("lane_count"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_transform_affine_dense_field",
           tracked_native_program_method(&Program::cpu_transform_affine_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_merge_available", &Program::cpu_add_merge_available)
      .def("cpu_add_merge_ndarray", tracked_native_program_method(&Program::cpu_add_merge_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_scaled_ndarray", tracked_native_program_method(&Program::cpu_add_scaled_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("scale"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_scalar_ndarray_to_ndarray",
           tracked_native_program_method(&Program::cpu_add_scalar_ndarray_to_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("scale"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_merge_strided_ndarray",
           tracked_native_program_method(&Program::cpu_add_merge_strided_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_merge_dense_field",
           tracked_native_program_method(&Program::cpu_add_merge_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_scaled_dense_field",
           tracked_native_program_method(&Program::cpu_add_scaled_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("scale"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_add_scalar_field_to_dense_field",
           tracked_native_program_method(&Program::cpu_add_scalar_field_to_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_indexed_copy_available", &Program::cpu_indexed_copy_available)
      .def("cpu_indexed_copy_workspace_bytes",
           &Program::cpu_indexed_copy_workspace_bytes)
      .def("cpu_gather_ndarray", tracked_native_program_method(&Program::cpu_gather_ndarray),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_strided_ndarray",
           tracked_native_program_method(&Program::cpu_gather_strided_ndarray), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("item_bytes"),
           py::arg("src_offset"), py::arg("src_stride"),
           py::arg("dst_offset"), py::arg("dst_stride"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_dense_field", tracked_native_program_method(&Program::cpu_gather_dense_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_dense_field_packed",
           tracked_native_program_method(&Program::cpu_gather_dense_field_packed), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_dense_field_packed_indices_field",
           tracked_native_program_method(&Program::cpu_gather_dense_field_packed_indices_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_dense_field_indices_field",
           tracked_native_program_method(&Program::cpu_gather_dense_field_indices_field), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("indices_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_add_ndarray", tracked_native_program_method(&Program::cpu_gather_add_ndarray),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_add_dense_field",
           tracked_native_program_method(&Program::cpu_gather_add_dense_field), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_gather_add_dense_field_indices_field",
           tracked_native_program_method(&Program::cpu_gather_add_dense_field_indices_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_ndarray", tracked_native_program_method(&Program::cpu_scatter_ndarray),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_strided_ndarray",
            tracked_native_program_method(&Program::cpu_scatter_strided_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("item_bytes"),
            py::arg("src_offset"), py::arg("src_stride"),
            py::arg("dst_offset"), py::arg("dst_stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_dense_field", tracked_native_program_method(&Program::cpu_scatter_dense_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_dense_field_packed",
            tracked_native_program_method(&Program::cpu_scatter_dense_field_packed), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_dense_field_packed_indices_field",
            tracked_native_program_method(&Program::cpu_scatter_dense_field_packed_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::arg("lane_count"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_dense_field_indices_field",
            tracked_native_program_method(&Program::cpu_scatter_dense_field_indices_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("indices_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_add_available", &Program::cpu_scatter_add_available)
       .def("cpu_scatter_add_workspace_bytes",
            &Program::cpu_scatter_add_workspace_bytes)
       .def("cpu_scatter_add_clear_workspace",
            &Program::cpu_scatter_add_clear_workspace,
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_add_ndarray", tracked_native_program_method(&Program::cpu_scatter_add_ndarray),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_add_member_ndarray",
            tracked_native_program_method(&Program::cpu_scatter_add_member_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("offset"), py::arg("stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_add_strided_ndarray",
            tracked_native_program_method(&Program::cpu_scatter_add_strided_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_offset"), py::arg("src_stride"),
            py::arg("dst_offset"), py::arg("dst_stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_add_dense_field",
            tracked_native_program_method(&Program::cpu_scatter_add_dense_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_scatter_add_dense_field_indices_field",
            tracked_native_program_method(&Program::cpu_scatter_add_dense_field_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
       .def("cpu_bucket_builder_available",
            &Program::cpu_bucket_builder_available)
       .def("cpu_bucket_builder_workspace_bytes",
            &Program::cpu_bucket_builder_workspace_bytes)
       .def("cpu_bucket_builder_clear_workspace",
            [](Program &program) {
              program.primitive_workspace_arena().clear(
                  PrimitiveWorkspaceBackend::cpu,
                  PrimitiveWorkspaceFamily::bucket);
            },
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_bucket_builder_i32_ndarray",
            tracked_native_program_method(&Program::cpu_bucket_builder_i32_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_bucket_builder_ndarray",
            tracked_native_program_method(&Program::cpu_bucket_builder_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("value_type"), py::call_guard<py::gil_scoped_release>())
       .def("cpu_bucket_builder_dense_field",
            tracked_native_program_method(&Program::cpu_bucket_builder_dense_field), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("value_type"), py::arg("n"), py::arg("num_bins"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_available",
            &Program::cpu_grouped_reduce_available)
       .def("cpu_grouped_reduce_ndarray", tracked_native_program_method(&Program::cpu_grouped_reduce_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_dense_field",
            tracked_native_program_method(&Program::cpu_grouped_reduce_dense_field), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("value_type"),
            py::arg("n"), py::arg("num_groups"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_member_ndarray",
            tracked_native_program_method(&Program::cpu_grouped_reduce_member_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("value_type"),
            py::arg("offset"), py::arg("stride"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_strided_ndarray",
            tracked_native_program_method(&Program::cpu_grouped_reduce_strided_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("value_type"),
            py::arg("values_offset"), py::arg("values_stride"),
            py::arg("output_offset"), py::arg("output_stride"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_strided_keys_ndarray",
            tracked_native_program_method(&Program::cpu_grouped_reduce_strided_keys_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("value_type"),
            py::arg("keys_offset"), py::arg("keys_stride"),
            py::arg("values_offset"), py::arg("values_stride"),
            py::arg("output_offset"), py::arg("output_stride"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_workspace_bytes",
            &Program::cpu_grouped_reduce_workspace_bytes)
       .def("cpu_grouped_reduce_clear_workspace",
            &Program::cpu_grouped_reduce_clear_workspace,
            py::call_guard<py::gil_scoped_release>())
       .def("cpu_grouped_reduce_i32_ndarray",
            tracked_native_program_method(&Program::cpu_grouped_reduce_i32_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>());
}

void bind_vulkan_data_movement(ProgramBinding &program) {
  program
      .def("vulkan_transform_available", &Program::vulkan_transform_available)
      .def("vulkan_transform_value_type_available",
           &Program::vulkan_transform_value_type_available,
           py::arg("value_type"))
      .def("vulkan_transform_clear_workspace",
           &Program::vulkan_transform_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_workspace_bytes",
           &Program::vulkan_transform_workspace_bytes)
      .def("vulkan_transform_affine_ndarray",
           tracked_native_program_method(&Program::vulkan_transform_affine_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_ndarray_trusted",
           tracked_native_program_method(&Program::vulkan_transform_affine_ndarray_trusted), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_indexed_affine_ndarray",
           tracked_native_program_method(&Program::vulkan_transform_indexed_affine_ndarray), py::arg("src"),
           py::arg("transformed"), py::arg("indices"), py::arg("gathered"),
           py::arg("dst"), py::arg("value_type"),
           py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_member_ndarray",
           tracked_native_program_method(&Program::vulkan_transform_affine_member_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_transform_affine_strided_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_strided_ndarray_trusted",
           tracked_native_program_method(&Program::vulkan_transform_affine_strided_ndarray_trusted),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_offset"), py::arg("src_stride"),
           py::arg("dst_offset"), py::arg("dst_stride"), py::arg("scale"),
           py::arg("bias"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_packed_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_transform_affine_packed_strided_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("lane_count"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_dense_field",
           tracked_native_program_method(&Program::vulkan_transform_affine_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_transform_affine_dense_field_trusted",
           tracked_native_program_method(&Program::vulkan_transform_affine_dense_field_trusted),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::arg("n"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_zero_dense_field", tracked_native_program_method(&Program::vulkan_zero_dense_field),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_zero_dense_fields", tracked_native_program_method(&Program::vulkan_zero_dense_fields),
           py::arg("dsts"), py::arg("value_types"), py::arg("ns"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_add_merge_available", &Program::vulkan_add_merge_available)
      .def("vulkan_add_merge_value_type_available",
           &Program::vulkan_add_merge_value_type_available,
           py::arg("value_type"))
      .def("vulkan_add_merge_clear_workspace",
           &Program::vulkan_add_merge_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_add_merge_workspace_bytes",
           &Program::vulkan_add_merge_workspace_bytes)
      .def("vulkan_add_merge_ndarray", tracked_native_program_method(&Program::vulkan_add_merge_ndarray),
           py::arg("src"), py::arg("dst"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_add_merge_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_add_merge_strided_ndarray), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("src_offset"),
           py::arg("src_stride"), py::arg("dst_offset"),
           py::arg("dst_stride"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_add_merge_dense_field",
           tracked_native_program_method(&Program::vulkan_add_merge_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_add_scalar_field_to_dense_field",
           tracked_native_program_method(&Program::vulkan_add_scalar_field_to_dense_field), py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_indexed_copy_available",
           &Program::vulkan_indexed_copy_available)
      .def("vulkan_indexed_copy_clear_workspace",
           &Program::vulkan_indexed_copy_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_indexed_copy_workspace_bytes",
           &Program::vulkan_indexed_copy_workspace_bytes)
      .def("vulkan_gather_ndarray", tracked_native_program_method(&Program::vulkan_gather_ndarray),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_gather_strided_ndarray",
           tracked_native_program_method(&Program::vulkan_gather_strided_ndarray), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("item_bytes"),
           py::arg("src_offset"), py::arg("src_stride"),
           py::arg("dst_offset"), py::arg("dst_stride"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_gather_dense_field", tracked_native_program_method(&Program::vulkan_gather_dense_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_gather_dense_field_packed",
           tracked_native_program_method(&Program::vulkan_gather_dense_field_packed), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_gather_dense_field_packed_indices_field",
           tracked_native_program_method(&Program::vulkan_gather_dense_field_packed_indices_field),
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_gather_dense_field_indices_field",
           tracked_native_program_method(&Program::vulkan_gather_dense_field_indices_field), py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("indices_n"), py::arg("dst_n"),
           py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_ndarray", tracked_native_program_method(&Program::vulkan_scatter_ndarray),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_strided_ndarray",
            tracked_native_program_method(&Program::vulkan_scatter_strided_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("item_bytes"),
            py::arg("src_offset"), py::arg("src_stride"),
            py::arg("dst_offset"), py::arg("dst_stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_dense_field",
            tracked_native_program_method(&Program::vulkan_scatter_dense_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_dense_field_packed",
            tracked_native_program_method(&Program::vulkan_scatter_dense_field_packed), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_dense_field_packed_indices_field",
            tracked_native_program_method(&Program::vulkan_scatter_dense_field_packed_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::arg("lane_count"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_dense_field_indices_field",
            tracked_native_program_method(&Program::vulkan_scatter_dense_field_indices_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("indices_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_add_available",
            &Program::vulkan_scatter_add_available)
       .def("vulkan_scatter_add_value_type_available",
            &Program::vulkan_scatter_add_value_type_available,
            py::arg("value_type"))
       .def("vulkan_scatter_add_clear_workspace",
            &Program::vulkan_scatter_add_clear_workspace,
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_add_workspace_bytes",
            &Program::vulkan_scatter_add_workspace_bytes)
       .def("vulkan_scatter_add_ndarray",
            tracked_native_program_method(&Program::vulkan_scatter_add_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_add_member_ndarray",
            tracked_native_program_method(&Program::vulkan_scatter_add_member_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("offset"), py::arg("stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_add_strided_ndarray",
            tracked_native_program_method(&Program::vulkan_scatter_add_strided_ndarray), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_offset"), py::arg("src_stride"),
            py::arg("dst_offset"), py::arg("dst_stride"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_add_dense_field",
            tracked_native_program_method(&Program::vulkan_scatter_add_dense_field), py::arg("src"),
            py::arg("indices"), py::arg("dst"), py::arg("value_type"),
            py::arg("src_n"), py::arg("dst_n"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_scatter_add_dense_field_indices_field",
            tracked_native_program_method(&Program::vulkan_scatter_add_dense_field_indices_field),
            py::arg("src"), py::arg("indices"), py::arg("dst"),
            py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
            py::arg("dst_n"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_bucket_builder_available",
            &Program::vulkan_bucket_builder_available)
       .def("vulkan_bucket_builder_clear_workspace",
            &Program::vulkan_bucket_builder_clear_workspace,
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_bucket_builder_workspace_bytes",
            &Program::vulkan_bucket_builder_workspace_bytes)
       .def("vulkan_bucket_builder_value_type_available",
            &Program::vulkan_bucket_builder_value_type_available,
            py::arg("value_type"))
       .def("vulkan_bucket_builder_i32_ndarray",
            tracked_native_program_method(&Program::vulkan_bucket_builder_i32_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("cursor"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_bucket_builder_ndarray",
            tracked_native_program_method(&Program::vulkan_bucket_builder_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("cursor"), py::arg("value_type"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_bucket_builder_dense_field",
            tracked_native_program_method(&Program::vulkan_bucket_builder_dense_field), py::arg("keys"),
            py::arg("values"), py::arg("offsets"), py::arg("output"),
            py::arg("cursor"), py::arg("value_type"), py::arg("n"),
            py::arg("num_bins"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_available",
            &Program::vulkan_grouped_reduce_available)
       .def("vulkan_grouped_reduce_value_type_available",
            &Program::vulkan_grouped_reduce_value_type_available,
            py::arg("value_type"))
       .def("vulkan_grouped_reduce_atomic_value_type_available",
            &Program::vulkan_grouped_reduce_atomic_value_type_available,
            py::arg("value_type"))
       .def("vulkan_grouped_reduce_atomic_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_atomic_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("value_type"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_atomic_dense_field",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_atomic_dense_field),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("n"), py::arg("num_groups"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_atomic_member_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_atomic_member_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("offset"), py::arg("stride"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_atomic_strided_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_atomic_strided_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("values_offset"),
            py::arg("values_stride"), py::arg("output_offset"),
            py::arg("output_stride"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_atomic_strided_keys_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_atomic_strided_keys_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("value_type"), py::arg("keys_offset"),
            py::arg("keys_stride"), py::arg("values_offset"),
            py::arg("values_stride"), py::arg("output_offset"),
            py::arg("output_stride"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_clear_workspace",
            &Program::vulkan_grouped_reduce_clear_workspace,
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_workspace_bytes",
            &Program::vulkan_grouped_reduce_workspace_bytes)
       .def("vulkan_grouped_reduce_i32_atomic_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_i32_atomic_ndarray),
            py::arg("keys"), py::arg("values"), py::arg("output"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_i32_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_i32_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("offsets"),
            py::arg("scratch"), py::arg("cursor"), py::arg("op"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_grouped_reduce_ndarray",
            tracked_native_program_method(&Program::vulkan_grouped_reduce_ndarray), py::arg("keys"),
            py::arg("values"), py::arg("output"), py::arg("offsets"),
            py::arg("scratch"), py::arg("cursor"), py::arg("value_type"),
            py::arg("op"), py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
