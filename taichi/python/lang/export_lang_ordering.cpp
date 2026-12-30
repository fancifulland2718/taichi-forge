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
#include "taichi/program/execution/dense_field_planes.h"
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

namespace {
std::size_t checked_buffer_nbytes(const py::buffer_info &info,
                                  const char *invalid_message,
                                  const char *oversized_message) {
  TI_ERROR_IF(info.ndim < 0 || info.itemsize < 0 || info.size < 0, "{}",
              invalid_message);
  const auto size = static_cast<std::size_t>(info.size);
  const auto itemsize = static_cast<std::size_t>(info.itemsize);
  TI_ERROR_IF(itemsize != 0 &&
                  size > std::numeric_limits<std::size_t>::max() / itemsize,
              "{}", oversized_message);
  return size * itemsize;
}
}  // namespace

void bind_device_sort_scan(ProgramBinding &program) {
  program
      .def("cuda_device_radix_sort_available",
           &Program::cuda_device_radix_sort_available)
      .def("cuda_device_radix_sort_clear_workspace",
           &Program::cuda_device_radix_sort_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_radix_sort_workspace_bytes",
           &Program::cuda_device_radix_sort_workspace_bytes)
      .def("cuda_device_radix_sort_ndarray",
           tracked_native_program_method(&Program::cuda_device_radix_sort_ndarray),
           py::arg("keys"), py::arg("values"), py::arg("key_type"),
           py::arg("value_type"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_radix_sort_keys_ndarray",
           [](Program *program, Ndarray *keys, int key_type, int nan_policy) {
             return program->cuda_device_radix_sort_ndarray(
                 keys, nullptr, key_type, 0, nan_policy);
           },
           py::arg("keys"), py::arg("key_type"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_radix_sort_dense_field",
           tracked_native_program_method(&Program::cuda_device_radix_sort_dense_field),
           py::arg("keys"), py::arg("values"), py::arg("key_type"),
           py::arg("value_type"), py::arg("n"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_radix_sort_keys_dense_field",
           [](Program *program, SNode *keys, int key_type, std::size_t n,
              int nan_policy) {
             return program->cuda_device_radix_sort_dense_field(
                 keys, nullptr, key_type, 0, n, nan_policy);
           },
           py::arg("keys"), py::arg("key_type"), py::arg("n"),
           py::arg("nan_policy"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_radix_sort_available",
           &Program::cuda_cub_radix_sort_available)
      .def("cuda_cub_radix_sort_clear_workspace",
           &Program::cuda_cub_radix_sort_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_radix_sort_workspace_bytes",
           &Program::cuda_cub_radix_sort_workspace_bytes)
      .def("cuda_cub_radix_sort_ndarray",
           tracked_native_program_method(&Program::cuda_cub_radix_sort_ndarray), py::arg("keys"),
           py::arg("values"), py::arg("key_type"), py::arg("value_type"),
           py::arg("mode"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_radix_sort_keys_ndarray",
           [](Program *program, Ndarray *keys, int key_type, int mode,
              int nan_policy) {
             return program->cuda_cub_radix_sort_ndarray(keys, nullptr,
                                                         key_type, 0, mode,
                                                         nan_policy);
           },
           py::arg("keys"), py::arg("key_type"), py::arg("mode"),
           py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_radix_sort_dense_field",
           tracked_native_program_method(&Program::cuda_cub_radix_sort_dense_field), py::arg("keys"),
           py::arg("values"), py::arg("key_type"), py::arg("value_type"),
           py::arg("n"), py::arg("mode"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_radix_sort_keys_dense_field",
           [](Program *program, SNode *keys, int key_type, std::size_t n,
              int mode, int nan_policy) {
             return program->cuda_cub_radix_sort_dense_field(
                 keys, nullptr, key_type, 0, n, mode, nan_policy);
           },
           py::arg("keys"), py::arg("key_type"), py::arg("n"),
           py::arg("mode"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_stable_sort_available", &Program::cpu_stable_sort_available)
      .def("cpu_stable_sort_ndarray", tracked_native_program_method(&Program::cpu_stable_sort_ndarray),
           py::arg("keys"), py::arg("values"), py::arg("key_type"),
           py::arg("value_type"), py::arg("descending"),
           py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_stable_sort_keys_ndarray",
           [](Program *program, Ndarray *keys, int key_type, bool descending,
              int nan_policy) {
             return program->cpu_stable_sort_ndarray(
                 keys, nullptr, key_type, 0, descending, nan_policy);
           },
           py::arg("keys"), py::arg("key_type"), py::arg("descending"),
           py::arg("nan_policy"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_stable_sort_dense_field",
           tracked_native_program_method(&Program::cpu_stable_sort_dense_field), py::arg("keys"),
           py::arg("values"), py::arg("key_type"), py::arg("value_type"),
           py::arg("n"), py::arg("descending"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_stable_sort_keys_dense_field",
           [](Program *program, SNode *keys, int key_type, std::size_t n,
              bool descending, int nan_policy) {
             return program->cpu_stable_sort_dense_field(
                 keys, nullptr, key_type, 0, n, descending, nan_policy);
           },
           py::arg("keys"), py::arg("key_type"), py::arg("n"),
           py::arg("descending"), py::arg("nan_policy"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_scan_available", &Program::cuda_device_scan_available)
      .def("cuda_device_scan_clear_workspace",
           &Program::cuda_device_scan_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_scan_workspace_bytes",
           &Program::cuda_device_scan_workspace_bytes)
      .def("cuda_device_inclusive_scan_ndarray",
           tracked_native_program_method(&Program::cuda_device_inclusive_scan_ndarray),
           py::arg("data"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_reverse_scan_ndarray",
           tracked_native_program_method(&Program::cuda_device_inclusive_reverse_scan_ndarray),
           py::arg("data"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_scan_member_ndarray",
           tracked_native_program_method(&Program::cuda_device_inclusive_scan_member_ndarray),
           py::arg("data"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_reverse_scan_member_ndarray",
           tracked_native_program_method(&Program::cuda_device_inclusive_reverse_scan_member_ndarray),
           py::arg("data"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_scan_dense_field",
           tracked_native_program_method(&Program::cuda_device_inclusive_scan_dense_field),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_reverse_scan_dense_field",
           tracked_native_program_method(&Program::cuda_device_inclusive_reverse_scan_dense_field),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_scan_dense_field_packed",
           tracked_native_program_method(&Program::cuda_device_inclusive_scan_dense_field_packed),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_inclusive_reverse_scan_dense_field_packed",
           tracked_native_program_method(&Program::cuda_device_inclusive_reverse_scan_dense_field_packed),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_scan_available", &Program::cuda_cub_scan_available)
      .def("cuda_cub_scan_clear_workspace",
           &Program::cuda_cub_scan_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_scan_workspace_bytes",
           &Program::cuda_cub_scan_workspace_bytes)
      .def("cuda_cub_inclusive_scan_ndarray",
           tracked_native_program_method(&Program::cuda_cub_inclusive_scan_ndarray), py::arg("data"),
           py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_reverse_scan_ndarray",
           tracked_native_program_method(&Program::cuda_cub_inclusive_reverse_scan_ndarray), py::arg("data"),
           py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_scan_member_ndarray",
           tracked_native_program_method(&Program::cuda_cub_inclusive_scan_member_ndarray), py::arg("data"),
           py::arg("value_type"), py::arg("offset"), py::arg("stride"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_reverse_scan_member_ndarray",
           tracked_native_program_method(&Program::cuda_cub_inclusive_reverse_scan_member_ndarray),
           py::arg("data"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_scan_dense_field",
           tracked_native_program_method(&Program::cuda_cub_inclusive_scan_dense_field), py::arg("data"),
           py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_reverse_scan_dense_field",
           tracked_native_program_method(&Program::cuda_cub_inclusive_reverse_scan_dense_field),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_scan_dense_field_packed",
           tracked_native_program_method(&Program::cuda_cub_inclusive_scan_dense_field_packed),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_inclusive_reverse_scan_dense_field_packed",
           tracked_native_program_method(&Program::cuda_cub_inclusive_reverse_scan_dense_field_packed),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_compact_available",
           &Program::cuda_device_compact_available)
      .def("cuda_device_compact_ndarray",
           tracked_native_program_method(&Program::cuda_device_compact_ndarray),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_compact_dense_field",
           tracked_native_program_method(
               &Program::cuda_device_compact_dense_field),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_compact_clear_workspace",
           &Program::cuda_device_compact_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_device_compact_workspace_bytes",
           &Program::cuda_device_compact_workspace_bytes)
      .def("cuda_cub_select_available", &Program::cuda_cub_select_available)
      .def("cuda_cub_select_clear_workspace",
           &Program::cuda_cub_select_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_select_workspace_bytes",
           &Program::cuda_cub_select_workspace_bytes)
      .def("cuda_cub_select_ndarray", tracked_native_program_method(&Program::cuda_cub_select_ndarray),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_select_dense_field",
           tracked_native_program_method(&Program::cuda_cub_select_dense_field), py::arg("values"),
           py::arg("flags"), py::arg("output"), py::arg("count"),
           py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cuda_cub_select_i32_ndarray",
           tracked_native_program_method(&Program::cuda_cub_select_i32_ndarray), py::arg("values"),
           py::arg("flags"), py::arg("output"), py::arg("count"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_cpu_scan_and_transfer(ProgramBinding &program) {
  program
      .def("cpu_scan_available", &Program::cpu_scan_available)
      .def("cpu_scan_workspace_bytes", &Program::cpu_scan_workspace_bytes)
      .def("cpu_inclusive_scan_ndarray",
           tracked_native_program_method(&Program::cpu_inclusive_scan_ndarray), py::arg("data"),
           py::arg("value_type"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_reverse_scan_ndarray",
           tracked_native_program_method(&Program::cpu_inclusive_reverse_scan_ndarray), py::arg("data"),
           py::arg("value_type"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_scan_member_ndarray",
           tracked_native_program_method(&Program::cpu_inclusive_scan_member_ndarray), py::arg("data"),
           py::arg("value_type"), py::arg("offset"), py::arg("stride"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_reverse_scan_member_ndarray",
           tracked_native_program_method(&Program::cpu_inclusive_reverse_scan_member_ndarray),
           py::arg("data"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_scan_dense_field",
           tracked_native_program_method(&Program::cpu_inclusive_scan_dense_field), py::arg("data"),
           py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_reverse_scan_dense_field",
           tracked_native_program_method(&Program::cpu_inclusive_reverse_scan_dense_field), py::arg("data"),
           py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_scan_dense_field_packed",
           tracked_native_program_method(&Program::cpu_inclusive_scan_dense_field_packed), py::arg("data"),
           py::arg("value_type"), py::arg("n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_inclusive_reverse_scan_dense_field_packed",
           tracked_native_program_method(&Program::cpu_inclusive_reverse_scan_dense_field_packed),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("cpu_compact_available", &Program::cpu_compact_available)
      .def("cpu_compact_workspace_bytes", &Program::cpu_compact_workspace_bytes)
      .def("fill_dense_field", &Program::fill_dense_field, py::arg("dst"),
           py::arg("value_type"), py::arg("value_bits"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("fill_dense_field_packed", &Program::fill_dense_field_packed,
           py::arg("dst"), py::arg("value_type"), py::arg("value_bits"),
           py::arg("n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("transform_affine_dense_field_packed",
           &Program::transform_affine_dense_field_packed, py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::arg("scale"), py::arg("bias"),
           py::call_guard<py::gil_scoped_release>())
      .def("copy_dense_field", &Program::copy_dense_field, py::arg("dst"),
           py::arg("src"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("copy_dense_field_packed", &Program::copy_dense_field_packed,
           py::arg("dst"), py::arg("src"), py::arg("value_type"),
           py::arg("n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_copy_dense_field_to_ndarray",
           tracked_native_program_method(
               &Program::copy_dense_field_to_ndarray),
           py::arg("dst"), py::arg("src"), py::arg("value_type"),
           py::arg("n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_copy_ndarray_to_dense_field",
           tracked_native_program_method(
               &Program::copy_ndarray_to_dense_field),
           py::arg("dst"), py::arg("src"), py::arg("value_type"),
           py::arg("n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "copy_dense_field_from_host",
          [](Program &program, SNode *dst, py::buffer src, int value_type,
             std::size_t n) {
            py::buffer_info info = src.request();
            const auto src_ptr =
                reinterpret_cast<std::uintptr_t>(info.ptr);
            const std::size_t src_bytes = checked_buffer_nbytes(
                info,
                "Native dense field host copy received an invalid source "
                "buffer.",
                "Native dense field host copy received an oversized source "
                "buffer.");
            py::gil_scoped_release release;
            program.copy_dense_field_from_host(dst, src_ptr, src_bytes,
                                               value_type, n);
          },
          py::arg("dst"), py::arg("src"), py::arg("value_type"), py::arg("n"))
      .def(
          "copy_dense_field_packed_from_host",
          [](Program &program, SNode *dst, py::buffer src, int value_type,
             std::size_t n, int lane_count) {
            py::buffer_info info = src.request();
            const auto src_ptr =
                reinterpret_cast<std::uintptr_t>(info.ptr);
            const std::size_t src_bytes = checked_buffer_nbytes(
                info,
                "Native packed dense field host copy received an invalid "
                "source buffer.",
                "Native packed dense field host copy received an oversized "
                "source buffer.");
            py::gil_scoped_release release;
            program.copy_dense_field_packed_from_host(
                dst, src_ptr, src_bytes, value_type, n, lane_count);
          },
          py::arg("dst"), py::arg("src"), py::arg("value_type"), py::arg("n"),
          py::arg("lane_count"))
      .def(
          "copy_dense_field_to_host",
          [](Program &program, SNode *src, py::buffer dst, int value_type,
             std::size_t n) {
            py::buffer_info info = dst.request();
            const auto dst_ptr = reinterpret_cast<std::uintptr_t>(info.ptr);
            const std::size_t dst_bytes = checked_buffer_nbytes(
                info,
                "Native dense field host readback received an invalid "
                "destination buffer.",
                "Native dense field host readback received an oversized "
                "destination buffer.");
            py::gil_scoped_release release;
            program.copy_dense_field_to_host(src, dst_ptr, dst_bytes,
                                             value_type, n);
          },
          py::arg("src"), py::arg("dst"), py::arg("value_type"), py::arg("n"))
      .def(
          "_try_copy_dense_field_planes_from_host",
          [](Program &program, const std::vector<SNode *> &planes,
             py::array src, int value_type, std::size_t n) {
            const auto arch = program.compile_config().arch;
            if (arch != Arch::cuda && arch != Arch::vulkan) {
              return false;
            }
            const char kind = src.dtype().kind();
            if (!(src.flags() & py::array::c_style) ||
                (kind != 'i' && kind != 'u' && kind != 'f')) {
              throw py::value_error(
                  "Dense field upload requires a contiguous numeric array");
            }
            auto info = src.request();
            const auto bytes = checked_buffer_nbytes(
                info, "Invalid dense field buffer", "Oversized dense field buffer");
            py::gil_scoped_release release;
            auto guard = program.acquire_runtime_resource_submission_guard();
            if (!program_detail::dense_field_plane_span(program, planes, bytes, n)) {
              return false;
            }
            // The validated span starts at the first scalar field. Reuse its
            // synchronous upload and the existing Vulkan staging allocation.
            program.copy_dense_field_from_host(
                planes.front(), reinterpret_cast<std::uintptr_t>(info.ptr),
                bytes, value_type, info.size);
            return true;
          })
      .def(
          "_try_copy_dense_field_planes_to_host",
          [](Program &program, const std::vector<SNode *> &planes,
             py::array dst, std::size_t n) {
            const char kind = dst.dtype().kind();
            if (!dst.writeable() || !(dst.flags() & py::array::c_style) ||
                (kind != 'i' && kind != 'u' && kind != 'f')) {
              throw py::value_error(
                  "Dense field readback requires a writable contiguous numeric array");
            }
            auto info = dst.request();
            const auto bytes = checked_buffer_nbytes(info, "Invalid dense field buffer",
                                                     "Oversized dense field buffer");
            py::gil_scoped_release release;
            return program.try_copy_dense_field_planes_to_host(
                planes, reinterpret_cast<std::uintptr_t>(info.ptr), bytes, n);
          })
      .def(
          "copy_dense_field_packed_to_host",
          [](Program &program, SNode *src, py::buffer dst, int value_type,
             std::size_t n, int lane_count) {
            py::buffer_info info = dst.request();
            const auto dst_ptr = reinterpret_cast<std::uintptr_t>(info.ptr);
            const std::size_t dst_bytes = checked_buffer_nbytes(
                info,
                "Native packed dense field host readback received an invalid "
                "destination buffer.",
                "Native packed dense field host readback received an "
                "oversized destination buffer.");
            py::gil_scoped_release release;
            program.copy_dense_field_packed_to_host(
                src, dst_ptr, dst_bytes, value_type, n, lane_count);
          },
          py::arg("src"), py::arg("dst"), py::arg("value_type"),
          py::arg("n"), py::arg("lane_count"))
      .def("add_merge_dense_field_packed",
           &Program::add_merge_dense_field_packed, py::arg("src"),
           py::arg("dst"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("scatter_add_dense_field_packed",
           &Program::scatter_add_dense_field_packed, py::arg("src"),
           py::arg("indices"), py::arg("dst"), py::arg("value_type"),
           py::arg("src_n"), py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("scatter_add_dense_field_packed_indices_field",
           &Program::scatter_add_dense_field_packed_indices_field,
           py::arg("src"), py::arg("indices"), py::arg("dst"),
           py::arg("value_type"), py::arg("src_n"), py::arg("indices_n"),
           py::arg("dst_n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_compact_ndarray", tracked_native_program_method(&Program::cpu_compact_ndarray),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_compact_dense_field", tracked_native_program_method(&Program::cpu_compact_dense_field),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("cpu_compact_i32_ndarray",
           tracked_native_program_method(&Program::cpu_compact_i32_ndarray), py::arg("values"),
           py::arg("flags"), py::arg("output"), py::arg("count"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_vulkan_sort_scan(ProgramBinding &program) {
  program
      .def("vulkan_radix_sort_available",
           &Program::vulkan_radix_sort_available)
      .def("vulkan_radix_sort_clear_workspace",
           &Program::vulkan_radix_sort_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_radix_sort_workspace_bytes",
           &Program::vulkan_radix_sort_workspace_bytes)
      .def("vulkan_radix_sort_cpu_profile_clear",
           &Program::vulkan_radix_sort_cpu_profile_clear)
      .def("vulkan_radix_sort_cpu_profile_report",
           &Program::vulkan_radix_sort_cpu_profile_report)
      .def("vulkan_scan_available", &Program::vulkan_scan_available)
      .def("vulkan_scan_value_type_available",
           &Program::vulkan_scan_value_type_available, py::arg("value_type"))
      .def("vulkan_scan_clear_workspace",
           &Program::vulkan_scan_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_scan_workspace_bytes",
           &Program::vulkan_scan_workspace_bytes)
      .def("vulkan_inclusive_scan_ndarray",
           tracked_native_program_method(&Program::vulkan_inclusive_scan_ndarray), py::arg("data"),
           py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_reverse_scan_ndarray",
           tracked_native_program_method(&Program::vulkan_inclusive_reverse_scan_ndarray), py::arg("data"),
           py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_scan_member_ndarray",
           tracked_native_program_method(&Program::vulkan_inclusive_scan_member_ndarray), py::arg("data"),
           py::arg("value_type"), py::arg("offset"), py::arg("stride"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_reverse_scan_member_ndarray",
           tracked_native_program_method(&Program::vulkan_inclusive_reverse_scan_member_ndarray),
           py::arg("data"), py::arg("value_type"), py::arg("offset"),
           py::arg("stride"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_scan_dense_field",
           tracked_native_program_method(&Program::vulkan_inclusive_scan_dense_field), py::arg("data"),
           py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_reverse_scan_dense_field",
           tracked_native_program_method(&Program::vulkan_inclusive_reverse_scan_dense_field),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_scan_dense_field_packed",
           tracked_native_program_method(&Program::vulkan_inclusive_scan_dense_field_packed), py::arg("data"),
           py::arg("value_type"), py::arg("n"), py::arg("lane_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_inclusive_reverse_scan_dense_field_packed",
           tracked_native_program_method(&Program::vulkan_inclusive_reverse_scan_dense_field_packed),
           py::arg("data"), py::arg("value_type"), py::arg("n"),
           py::arg("lane_count"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_compact_available", &Program::vulkan_compact_available)
      .def("vulkan_compact_clear_workspace",
           &Program::vulkan_compact_clear_workspace,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_compact_workspace_bytes",
           &Program::vulkan_compact_workspace_bytes)
      .def("vulkan_compact_ndarray", tracked_native_program_method(&Program::vulkan_compact_ndarray),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_compact_ndarray_bounded",
           tracked_native_program_method(
               &Program::vulkan_compact_ndarray_bounded),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"),
           py::arg("dispatch_packet"), py::arg("block_dim"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_compact_dense_field", tracked_native_program_method(&Program::vulkan_compact_dense_field),
           py::arg("values"), py::arg("flags"), py::arg("output"),
           py::arg("count"), py::arg("value_type"), py::arg("n"),
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_compact_i32_ndarray",
           tracked_native_program_method(&Program::vulkan_compact_i32_ndarray), py::arg("values"),
           py::arg("flags"), py::arg("output"), py::arg("count"),
           py::call_guard<py::gil_scoped_release>());
}

void bind_vulkan_radix_sort(ProgramBinding &program) {
  program
       .def("vulkan_radix_sort_u32_dense_field",
            tracked_native_program_method(&Program::vulkan_radix_sort_u32_dense_field), py::arg("keys"),
            py::arg("values"), py::arg("key_type"), py::arg("value_type"),
            py::arg("n"), py::call_guard<py::gil_scoped_release>())
       .def("vulkan_radix_sort_u32_keys_dense_field",
            [](Program *program, SNode *keys, int key_type, std::size_t n) {
              return program->vulkan_radix_sort_u32_dense_field(
                  keys, nullptr, key_type, 0, n);
            },
            py::arg("keys"), py::arg("key_type"), py::arg("n"),
            py::call_guard<py::gil_scoped_release>())
       .def("vulkan_radix_sort_u32_ndarray",
           tracked_native_program_method(&Program::vulkan_radix_sort_u32_ndarray), py::arg("keys"),
           py::arg("values"), py::arg("key_type"), py::arg("value_type"),
           py::arg("key_offset") = 0, py::arg("value_offset") = 0,
           py::arg("begin_bit") = 0, py::arg("end_bit") = -1,
           py::call_guard<py::gil_scoped_release>())
      .def("vulkan_radix_sort_u32_keys_ndarray",
           [](Program *program, Ndarray *keys, int key_type) {
             return program->vulkan_radix_sort_u32_ndarray(keys, nullptr,
                                                           key_type, 0);
           },
           py::arg("keys"), py::arg("key_type"),
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
