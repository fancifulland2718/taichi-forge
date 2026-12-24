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
#include "taichi/python/lang/export_lang_tracking.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_program_devices(ProgramBinding &program) {
  program
      .def("copy_ndarray_from_host",
           [](Program *program, Ndarray *dst, py::buffer src) {
             py::buffer_info info = src.request();
             const auto bytes = static_cast<std::size_t>(info.size) *
                                static_cast<std::size_t>(info.itemsize);
             py::gil_scoped_release release;
             program->copy_ndarray_from_host(dst, info.ptr, bytes);
           })
      .def("copy_ndarray_to_host",
           [](Program *program, Ndarray *src, py::buffer dst) {
             py::buffer_info info = dst.request();
             TI_ERROR_IF(info.readonly,
                         "copy_ndarray_to_host received a read-only buffer.");
             const auto bytes = static_cast<std::size_t>(info.size) *
                                static_cast<std::size_t>(info.itemsize);
             py::gil_scoped_release release;
             program->copy_ndarray_to_host(src, info.ptr, bytes);
           })
      .def("cuda_matrix_mma_f16_f32_available",
           &Program::cuda_matrix_mma_f16_f32_available)
      .def("_cuda_async_tile_status", [](Program *program) {
        py::dict result;
        result["provider_available"] =
            program->cuda_async_tile_available();
        auto statistics = program->cuda_async_tile_statistics();
        result["lowered_specializations"] =
            statistics.at("lowered_specializations");
        result["copy_sites"] = statistics.at("copy_sites");
        for (const auto *key :
             {"candidates", "admitted", "lowered", "fallback", "rejected",
              "below_size", "read_write_bls", "unsupported_width",
              "non_direct_address", "alias_unknown",
              "shared_memory_pressure", "target_capability", "cost_gate"}) {
          result[key] = statistics.at(key);
        }
        result["minimum_bls_bytes"] =
            taichi::lang::cuda::detail::kCudaAsyncTileMinBlsBytes;
#ifdef TI_WITH_CUDA
        if (program->compile_config().arch == Arch::cuda) {
          auto &context = CUDAContext::get_instance();
          result["device_compute_capability"] =
              context.get_compute_capability();
          result["codegen_compute_capability"] =
              context.get_codegen_compute_capability();
          result["ptx_version"] = context.get_ptx_version();
        }
#endif
        return result;
      })
      .def("_cuda_device_identity", [](Program *program) {
        py::dict result;
#ifdef TI_WITH_CUDA
        TI_ERROR_IF(program->compile_config().arch != Arch::cuda,
                    "CUDA device identity requires the CUDA backend");
        auto &context = CUDAContext::get_instance();
        result["device_name"] = context.get_device_name();
        result["device_compute_capability"] =
            context.get_compute_capability();
        result["codegen_compute_capability"] =
            context.get_codegen_compute_capability();
        result["target"] = context.get_mcpu() + "|" + context.get_mattrs();
        int multiprocessor_count = 0;
        CUDADriver::get_instance().device_get_attribute(
            &multiprocessor_count,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            context.get_device());
        result["multiprocessor_count"] = multiprocessor_count;
#else
        TI_NOT_IMPLEMENTED
#endif
        return result;
      })
      .def("_cuda_matrix_mma_f16_f32",
           tracked_native_program_method(
               &Program::cuda_matrix_mma_f16_f32),
           py::arg("a"), py::arg("b"), py::arg("output"),
           py::arg("batch_count"), py::call_guard<py::gil_scoped_release>())
      .def("vulkan_ray_query_available",
           &Program::vulkan_ray_query_available)
      .def("vulkan_acceleration_structure_available",
           &Program::vulkan_acceleration_structure_available)
      .def("_vulkan_ray_query_properties",
           &Program::vulkan_ray_query_properties)
      .def("vulkan_cooperative_matrix_available",
           &Program::vulkan_cooperative_matrix_available)
      .def("_vulkan_cooperative_matrix_properties",
           &Program::vulkan_cooperative_matrix_properties)
      .def("_create_vulkan_triangle_ray_scene",
           tracked_native_program_method(
               &Program::create_vulkan_triangle_ray_scene),
           py::arg("vertices"), py::arg("indices"), py::arg("vertex_count"),
           py::arg("triangle_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_triangle_ray_query",
           tracked_native_program_method(
               &Program::vulkan_triangle_ray_query),
           py::arg("handle"), py::arg("rays"), py::arg("hits"),
           py::arg("ray_count"), py::arg("hit_indices") = nullptr,
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_vulkan_ray_query", &Program::prepare_vulkan_ray_query_storage,
           py::arg("handle"), py::arg("instance_tlas"), py::arg("rays"),
           py::arg("hits"), py::arg("ray_count"), py::arg("hit_indices") = nullptr,
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_vulkan_ray_query",
           tracked_native_program_method(&Program::execute_vulkan_ray_query),
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_vulkan_ray_geometry", &Program::prepare_vulkan_ray_geometry,
           py::arg("handle"), py::arg("independent_blas"), py::arg("vertices"),
           py::arg("indices"), py::arg("vertex_count"), py::arg("triangle_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_vulkan_ray_geometry",
           tracked_native_program_method(&Program::execute_vulkan_ray_geometry),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_triangle_ray_scene_memory_stats",
           [](Program &program, std::uint64_t handle) {
             const auto stats =
                 program.vulkan_triangle_ray_scene_memory_statistics(handle);
             py::dict result;
             result["geometry_input_requested_bytes"] =
                 stats.geometry_input_requested_bytes;
             result["acceleration_structure_requested_bytes"] =
                 stats.acceleration_structure_requested_bytes;
             result["build_scratch_requested_bytes"] =
                 stats.build_scratch_requested_bytes;
             result["known_requested_bytes"] = stats.known_requested_bytes;
             result["known_allocation_count"] = stats.known_allocation_count;
             result["opaque_driver_bytes"] = py::none();
             return result;
           },
           py::arg("handle"))
      .def("_destroy_vulkan_triangle_ray_scene",
           tracked_native_program_method(
               &Program::destroy_vulkan_triangle_ray_scene),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_aabb_blas_build", &Program::vulkan_aabb_blas_build)
      .def("_create_vulkan_triangle_blas_resource",
           tracked_native_program_method(
               &Program::create_vulkan_triangle_blas_resource),
           py::arg("vertex_count"), py::arg("triangle_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_instance_tlas_resource",
           tracked_native_program_method(
               &Program::create_vulkan_instance_tlas_resource),
           py::arg("blas_handles"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_instance_tlas_resource_with_sbt",
           tracked_native_program_method(
               &Program::create_vulkan_instance_tlas_resource_with_sbt),
           py::arg("blas_handles"), py::arg("sbt_record_offsets"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_triangle_blas_micromap_resource",
           tracked_native_program_method(
               &Program::create_vulkan_triangle_blas_micromap_resource),
           py::arg("vertex_count"), py::arg("triangle_count"),
           py::arg("data"), py::arg("descriptors"), py::arg("indices"),
           py::arg("indexed"), py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_triangle_blas_resource_with_opacity",
           tracked_native_program_method(
               &Program::create_vulkan_triangle_blas_resource_with_opacity),
           py::arg("vertex_count"), py::arg("triangle_count"), py::arg("opaque"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_instance_tlas_build",
           tracked_native_program_method(&Program::vulkan_instance_tlas_build),
           py::arg("handle"), py::arg("instances"), py::arg("update"),
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_vulkan_tlas_transforms",
           &Program::prepare_vulkan_tlas_transforms,
           py::arg("handle"), py::arg("transforms"), py::arg("instance_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_vulkan_tlas_transforms",
           tracked_native_program_method(&Program::execute_vulkan_tlas_transforms),
           py::arg("command"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_instance_tlas_query",
           tracked_native_program_method(&Program::vulkan_instance_tlas_query),
           py::arg("handle"), py::arg("rays"), py::arg("hits"),
           py::arg("ray_count"), py::arg("hit_indices") = nullptr,
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_ray_resource_memory_stats",
           [](Program &program, std::uint64_t handle) {
             const auto stats =
                 program.vulkan_ray_resource_memory_statistics(handle);
             py::dict result;
             result["geometry_input_requested_bytes"] =
                 stats.geometry_input_requested_bytes;
             result["acceleration_structure_requested_bytes"] =
                 stats.acceleration_structure_requested_bytes;
             result["build_scratch_requested_bytes"] =
                 stats.build_scratch_requested_bytes;
             result["known_requested_bytes"] = stats.known_requested_bytes;
             result["known_allocation_count"] = stats.known_allocation_count;
             result["opaque_driver_bytes"] = py::none();
             return result;
           },
           py::arg("handle"))
      .def("_vulkan_ray_kernel_resource_properties",
           &Program::vulkan_ray_kernel_resource_properties,
           py::arg("handle"))
      .def("_destroy_vulkan_ray_resource",
           tracked_native_program_method(&Program::destroy_vulkan_ray_resource),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
